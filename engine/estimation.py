"""
Task durations (uncertain) + learning how biased my estimates are.

model:
  log(D) ~ Normal(m, s^2)  -> lognormal. durations are positive and right-skewed,
  a 1h task sometimes takes 3h but never -1h, which is exactly that shape.

  likely = median  =>  m = log(likely)
  low/high = 10th/90th percentiles  =>  s = (log(high) - log(low)) / (2 * 1.2816)

bias: for each finished task r = log(actual / likely). r=0 is spot on, r=0.3 means
it took e^0.3 = 1.35x as long. r ~ Normal(mu, sigma^2) with BOTH unknown, so the
conjugate prior is Normal-Inverse-Gamma and the update is just a formula (see
Murphy 2007, "Conjugate Bayesian analysis of the Gaussian distribution", sec 3).

tags get their own posterior with the global one as prior ("partial pooling") -
2 data points on a tag -> stays near global, 30 -> mostly its own data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

Z90 = stats.norm.ppf(0.9)    # 1.2816
DEFAULT_LOG_SD = 0.35        # spread when someone only gives one number (~ +-35%)
POOLING = 5.0                # how many observations before the learned spread beats the stated one


@dataclass(frozen=True)
class NIG:
    mu: float       # best guess at the bias
    kappa: float    # how many observations that guess is "worth"
    alpha: float
    beta: float     # alpha/beta: belief about sigma^2
    n: int = 0      # real observations so far

    def update(self, xs):
        xs = np.asarray(xs, dtype=float)
        n = len(xs)
        if n == 0:
            return self
        xbar = xs.mean()
        k = self.kappa + n
        mu = (self.kappa * self.mu + n * xbar) / k
        a = self.alpha + n / 2
        b = (self.beta + 0.5 * ((xs - xbar) ** 2).sum()
             + self.kappa * n * (xbar - self.mu) ** 2 / (2 * k))
        return NIG(mu, k, a, b, self.n + n)

    @property
    def sigma2(self):
        # E[sigma^2] = beta / (alpha - 1)
        return self.beta / (self.alpha - 1)

    @property
    def mu_scale(self):
        # scale of the student-t marginal of mu
        return float(np.sqrt(self.beta / (self.alpha * self.kappa)))

    @property
    def mu_var(self):
        # its variance (finite because alpha > 1)
        return self.beta / ((self.alpha - 1) * self.kappa)

    @property
    def df(self):
        return 2 * self.alpha


# prior before any data: mu0 = 0.1 -> "you probably take ~10% longer than you think",
# E[sigma^2] = 0.12 -> misses of about +-35%. kappa0=1, alpha0=2 keeps it weak so a
# handful of real tasks takes over
PRIOR = NIG(mu=0.1, kappa=1.0, alpha=2.0, beta=0.12)


class Calibration:
    # learned bias, overall and per tag

    def __init__(self, history, prior=PRIOR):
        logs = [np.log(actual / likely) for likely, actual, _ in history]
        self.global_post = prior.update(logs)
        g = self.global_post
        tag_prior = NIG(g.mu, 2.0, 2.0, g.sigma2)    # the global belief, worth 2 observations
        per_tag = {}
        for (likely, actual, tags), r in zip(history, logs):
            for t in tags:
                per_tag.setdefault(t, []).append(r)
        self.tags = {t: tag_prior.update(rs) for t, rs in per_tag.items()}

    def for_tags(self, tags):
        # use whichever of the task's tags has the most data; '*' = global
        known = [(self.tags[t].n, t) for t in tags if t in self.tags]
        if not known:
            return "*", self.global_post
        _, best = max(known)
        return best, self.tags[best]


class DurationModel:
    """belief about the REMAINING minutes of n tasks (vectorised)"""

    def __init__(self, likely, low=None, high=None, progress=None, posteriors=None, groups=None):
        self.likely = np.asarray(likely, dtype=float)
        n = len(self.likely)
        low = np.full(n, np.nan) if low is None else np.asarray(low, dtype=float)
        high = np.full(n, np.nan) if high is None else np.asarray(high, dtype=float)
        ok = np.isfinite(low) & np.isfinite(high) & (high > low)
        self.user_sd = np.full(n, DEFAULT_LOG_SD)
        self.user_sd[ok] = (np.log(high[ok]) - np.log(low[ok])) / (2 * Z90)
        self.progress = np.zeros(n) if progress is None else np.asarray(progress, dtype=float)
        if posteriors is None:
            posteriors = [PRIOR] * n
        self.posteriors = posteriors
        self.groups = np.zeros(n, dtype=int) if groups is None else np.asarray(groups)

        self.bias_mu = np.array([p.mu for p in posteriors])
        self.bias_var = np.array([p.mu_var for p in posteriors])
        w = np.array([p.n / (p.n + POOLING) for p in posteriors])
        learned = np.array([p.sigma2 for p in posteriors])
        # noise of a single task = blend of stated spread and learned spread
        self.noise_sd = np.sqrt(w * learned + (1 - w) * self.user_sd ** 2)
        self.log_median = np.log(self.likely) + self.bias_mu
        # for point summaries also add the uncertainty about the bias itself
        self.total_sd = np.sqrt(self.noise_sd ** 2 + self.bias_var)

    @property
    def n(self):
        return len(self.likely)

    def quantile(self, q):
        # q-quantile of remaining minutes GIVEN it's already taken `progress` minutes.
        # log D ~ N(m, S^2) truncated to D > e:
        #   F_e = Phi((log e - m)/S),  Q = exp(m + S * Phi^-1(F_e + q(1 - F_e))) - e
        m, S, e = self.log_median, self.total_sd, self.progress
        with np.errstate(divide="ignore"):
            fe = np.where(e > 0, stats.norm.cdf((np.log(np.maximum(e, 1e-9)) - m) / S), 0.0)
        u = np.clip(fe + q * (1 - fe), 1e-12, 1 - 1e-12)
        return np.maximum(np.exp(m + S * stats.norm.ppf(u)) - e, 1.0)

    def sample(self, rng, n_runs):
        # random remaining durations, (n_runs, n). two layers:
        #  - one bias draw per run per calibration group, shared by every task in it
        #    (slow week = slow on ALL the coding tasks)
        #  - independent noise per task
        # the shared part matters a lot: independent errors average out and whole
        # projects basically never come out late, which is obviously wrong
        n = self.n
        bias = np.empty((n_runs, n))
        for g in np.unique(self.groups):
            idx = np.where(self.groups == g)[0]
            p = self.posteriors[idx[0]]
            t = stats.t.rvs(p.df, size=n_runs, random_state=rng)
            bias[:, idx] = (p.mu + p.mu_scale * t)[:, None]
        mean = np.log(self.likely) + bias
        s, e = self.noise_sd, self.progress
        with np.errstate(divide="ignore"):
            lo = np.where(e > 0, stats.norm.cdf((np.log(np.maximum(e, 1e-9)) - mean) / s), 0.0)
        u = lo + (1 - lo) * rng.random((n_runs, n))
        z = stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        return np.maximum(np.exp(mean + s * z) - e, 1.0)


def _mins(s):
    s = s.strip().lower()
    if s.endswith("h"):
        return float(s[:-1]) * 60
    return float(s.rstrip("m"))


def parse_estimate(text):
    # '45' -> likely only, '30-90' -> low/high (likely = geometric mean), '30/45/90' -> all 3
    # any slot can be '1.5h' or '90m'
    text = text.strip()
    if "/" in text:
        low, likely, high = (_mins(x) for x in text.split("/"))
    elif "-" in text:
        low, high = (_mins(x) for x in text.split("-"))
        likely = float(np.sqrt(low * high))
    else:
        return None, _mins(text), None
    if not (0 < low <= likely <= high):
        raise ValueError("Estimate must satisfy 0 < low <= likely <= high.")
    return low, likely, high
