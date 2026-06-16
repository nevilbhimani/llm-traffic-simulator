"""
distribution_fitter.py
-----------------------
Fits parametric distributions to empirical token counts and inter-arrival
times extracted from real vLLM / Azure traces.

Why these distributions?
    - Output token counts are right-skewed, non-negative, and arise from
      many multiplicative factors (task type, model behaviour, user phrasing).
      Log-normal is the canonical model for such quantities.
    - Inter-arrival times under independent user traffic follow an exponential
      distribution (the waiting-time distribution of a Poisson process).
      We verify this by checking the coefficient of variation ≈ 1.

Fitting is done via MLE (scipy default). We also run a KS test against the
fitted CDF so the caller knows how well the model actually fits.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class LognormalParams:
    """
    Parameters of a fitted log-normal distribution.

    scipy convention:  X ~ lognorm(s=sigma, loc=loc, scale=scale)
    Intuitive form:    log(X - loc) ~ Normal(mu, sigma^2)
                       where mu = log(scale)
    """
    sigma: float        # shape  — spread in log space
    loc:   float        # shift  — almost always 0 for token counts
    scale: float        # exp(mu) — exp of the log-space mean
    ks_pvalue: float    # KS-test p-value vs the fitted CDF

    @property
    def mu(self) -> float:
        return np.log(self.scale)

    @property
    def mean(self) -> float:
        """Analytical mean of the fitted distribution."""
        return np.exp(self.mu + 0.5 * self.sigma ** 2)

    @property
    def variance(self) -> float:
        return (np.exp(self.sigma ** 2) - 1) * np.exp(2 * self.mu + self.sigma ** 2)

    @property
    def second_moment(self) -> float:
        """E[X^2] = Var[X] + E[X]^2  — fed directly into the P-K formula."""
        return self.variance + self.mean ** 2

    @property
    def cv(self) -> float:
        return np.sqrt(self.variance) / self.mean

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.lognormal(mean=self.mu, sigma=self.sigma, size=n) + self.loc


@dataclass
class ExponentialParams:
    """Parameters of a fitted exponential distribution (inter-arrival times)."""
    rate: float         # λ — arrivals per second
    loc:  float         # shift (should be ≈ 0)
    ks_pvalue: float

    @property
    def mean_interarrival(self) -> float:
        return 1.0 / self.rate

    @property
    def cv(self) -> float:
        """CV of an exponential is always 1; deviation signals non-Poisson."""
        return 1.0

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.exponential(scale=1.0 / self.rate, size=n) + self.loc


# ---------------------------------------------------------------------------
# Fitting functions
# ---------------------------------------------------------------------------

def fit_lognormal(data: np.ndarray, label: str = "") -> LognormalParams:
    """
    Fit a log-normal distribution to `data` using MLE.

    We force loc=0 (floc=0) because token counts and durations are
    strictly positive — a location shift has no physical meaning here.
    """
    data = np.asarray(data, dtype=float)
    data = data[data > 0]           # guard: log-normal requires positive input

    sigma, loc, scale = stats.lognorm.fit(data, floc=0)

    # Kolmogorov-Smirnov goodness-of-fit test
    ks_stat, ks_p = stats.kstest(data, "lognorm", args=(sigma, loc, scale))

    params = LognormalParams(sigma=sigma, loc=loc, scale=scale, ks_pvalue=ks_p)

    if label:
        _report("log-normal", label, params.mean, params.cv, ks_p)

    return params


def fit_exponential(interarrival_times: np.ndarray,
                    label: str = "") -> ExponentialParams:
    """
    Fit an exponential distribution to inter-arrival times and report
    whether the CV ≈ 1 (i.e. whether Poisson arrivals are a good model).
    """
    data = np.asarray(interarrival_times, dtype=float)
    data = data[data > 0]

    # scipy parameterises as: f(x) = (1/scale) * exp(-(x-loc)/scale)
    # so scale = mean inter-arrival = 1/lambda
    loc, scale = stats.expon.fit(data, floc=0)
    rate = 1.0 / scale

    ks_stat, ks_p = stats.kstest(data, "expon", args=(loc, scale))

    # Empirical CV — should be ≈ 1 for Poisson traffic
    empirical_cv = data.std() / data.mean()

    params = ExponentialParams(rate=rate, loc=loc, ks_pvalue=ks_p)

    if label:
        _report("exponential", label, 1.0 / rate, empirical_cv, ks_p)
        if abs(empirical_cv - 1.0) > 0.3:
            print(f"  ⚠  CV = {empirical_cv:.2f} — arrivals may not be Poisson "
                  f"(bursty agentic traffic?)")

    return params


def compute_service_time_params(input_tokens: np.ndarray,
                                output_tokens: np.ndarray,
                                prefill_rate: float,
                                decode_rate: float) -> tuple[LognormalParams, float, float]:
    """
    Convert token counts into service time distributions.

    Service time = prefill_time + decode_time
        prefill_time = input_tokens  / prefill_rate   (tokens / tokens-per-sec)
        decode_time  = output_tokens / decode_rate

    We fit a log-normal to the *total* service time because that is what
    the M/G/1 P-K formula needs: E[S] and E[S^2].

    Parameters
    ----------
    prefill_rate : tokens/second the GPU can process during prefill phase
    decode_rate  : tokens/second the GPU produces during decode phase

    Returns
    -------
    (lognormal_params, E_S, E_S2)
        E_S  — mean service time in seconds
        E_S2 — second moment of service time (for P-K formula)
    """
    prefill_times = input_tokens  / prefill_rate
    decode_times  = output_tokens / decode_rate
    service_times = prefill_times + decode_times

    params = fit_lognormal(service_times, label="service time (s)")
    return params, params.mean, params.second_moment


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _report(dist_name: str, label: str, mean: float, cv: float, ks_p: float):
    print(f"[fit] {label}: {dist_name}  |  mean={mean:.4f}  "
          f"cv={cv:.3f}  ks_p={ks_p:.4f}")
