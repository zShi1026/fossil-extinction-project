"""Forward simulator for extinction + fossil recovery in a fixed cohort of taxa.

Time is measured as AGE in years before present (cal BP): larger = older.
The observation window is [T_END, T0] (default 8 ka to 40 ka).

Generative model
----------------
Cohort: K taxa, all alive at the window start T0 (40 ka).

Extinction ages T_i (one of two models)
  * "gradual":  each taxon has an independent constant extinction hazard `mu`
                (per kyr) starting at T0, i.e. T0 - T_i ~ Exponential(mu).
  * "pulse":    background hazard `mu` as above, but at age `tau` every taxon still
                alive goes extinct with probability `p`; pulse survivors continue
                with the background hazard.  p = 1 gives a single synchronous event.
  * "episode":  T_i ~ Uniform(tau, tau + delta): every taxon dies during an extinction
                episode of duration `delta` years that ends at age `tau`.
                delta = 0 is perfectly synchronous; large delta is staggered.
  All taxa in the real cohort are extinct, so simulated taxa that would survive
  past T_END are re-drawn (conditioning on extinction inside the window).

Fossil recovery (what gets radiocarbon dated)
  Dated specimens of taxon i form a Poisson process on [T_i, T0] with intensity
  rho_i * g(t), where
    * rho_i  is the taxon's sampling rate (dates per kyr at g = 1).
             Either common (rho_i = rho) or heterogeneous, rho_i ~ Gamma(shape=k, mean=rho).
    * g(t)   is a relative sampling-intensity curve through time (piecewise constant,
             mean 1 over the window) shared by all taxa: taphonomy + research effort +
             abundance all end up here.

Observation
  * Each true specimen age is observed with calibration error ~ Normal(0, s), with s
    resampled from the observed calibrated SDs.
  * Only dates whose observed age falls in [T_END, T0] are kept.
  * Taxa with zero dates in the window are not in the dataset (ascertainment), so
    simulated datasets keep only taxa with n_i >= 1.

Two simulation modes
  * `simulate_dataset(...)`   - fully generative (rho matters).
  * `simulate_conditional(n, ...)` - condition on each taxon's observed number of
    dates n_i: given T_i the n_i dates are iid with density proportional to g on
    [T_i, T0].  rho_i then drops out (Strauss & Sadler 1989; Faith & Surovell 2009).
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "megafauna_dates_clean.csv"
T0, T_END = 40_000.0, 8_000.0


# ----------------------------------------------------------------------------- data
def load_cohort(t0=T0, t_end=T_END, ams_only=False, min_dates=1):
    """Dates in the window, plus a per-taxon summary table.

    ams_only : drop conventional (non-AMS) dates, which are more prone to contamination.
    """
    d = pd.read_csv(DATA)
    d = d[(d.cal_median <= t0) & (d.cal_median >= t_end)]
    if ams_only:
        d = d[d.method == "AMS"]
    taxa = (d.groupby("taxon")
              .agg(n=("cal_median", "size"), lad=("cal_median", "min"),
                   fad=("cal_median", "max"), n_sites=("site", "nunique"))
              .query("n >= @min_dates").sort_values("n", ascending=False))
    d = d[d.taxon.isin(taxa.index)].reset_index(drop=True)
    return d, taxa


# ------------------------------------------------------------------ sampling curve g(t)
class SamplingCurve:
    """Piecewise-constant relative sampling intensity on bins `edges` (ages, ascending)."""

    def __init__(self, edges, weights):
        self.edges = np.asarray(edges, float)
        w = np.asarray(weights, float)
        widths = np.diff(self.edges)
        self.w = w / (w * widths).sum() * widths.sum()       # mean 1 over the window

    @classmethod
    def flat(cls, t0=T0, t_end=T_END):
        return cls([t_end, t0], [1.0])

    def mass(self, a, b):
        """Integral of g over [a, b] (ages, a < b), vectorised in a."""
        a = np.clip(np.asarray(a, float), self.edges[0], self.edges[-1])
        cum = np.concatenate([[0], np.cumsum(self.w * np.diff(self.edges))])
        F = lambda x: np.interp(x, self.edges, cum)
        return F(b) - F(a)

    def sample(self, lo, hi, size, rng):
        """Draw `size` ages from density proportional to g on [lo, hi]."""
        cum = np.concatenate([[0], np.cumsum(self.w * np.diff(self.edges))])
        F = lambda x: np.interp(x, self.edges, cum)
        u = rng.uniform(F(lo), F(hi), size)
        return np.interp(u, cum, self.edges)


def empirical_sampling_curve(dates, bin_width=2000, t0=T0, t_end=T_END, assume_after=None):
    """Crude estimate of g(t) from the pooled histogram of ALL dates in the window.

    Bins younger than `assume_after` (e.g. the suspected extinction age) are set equal
    to the first bin older than it, because after a mass extinction the pooled count
    no longer measures sampling intensity.  NOTE: this uses the data twice, and the
    choice of `assume_after` is an untestable assumption with these data alone.
    """
    edges = np.arange(t_end, t0 + 1, bin_width)
    h, _ = np.histogram(dates, edges)
    h = h.astype(float) + 0.5
    if assume_after is not None:
        k = np.searchsorted(edges, assume_after) - 1     # bin containing assume_after
        h[:k + 1] = h[k + 1]
    return SamplingCurve(edges, h)


# --------------------------------------------------------------------- extinction ages
def draw_extinction_ages(K, model, rng, mu=0.05, tau=12_800.0, p=1.0, delta=0.0,
                         t0=T0, t_end=T_END, max_tries=1000):
    """K extinction ages (years BP), conditioned on extinction inside [t_end, t0].

    mu is the background hazard per kyr ("gradual", "pulse").
    "episode": T_i ~ Uniform(tau, tau + delta) -- an extinction episode of duration
    delta years ending at age tau; delta = 0 is a single synchronous event.
    """
    out = np.empty(K)
    todo = np.arange(K)
    for _ in range(max_tries):
        m = len(todo)
        if m == 0:
            return out
        if mu > 0:
            T = t0 - rng.exponential(1000.0 / mu, m)
        else:
            T = np.full(m, -np.inf)
        if model == "pulse":
            alive_at_pulse = T < tau
            killed = alive_at_pulse & (rng.uniform(size=m) < p)
            T = np.where(killed, tau, T)
        elif model == "episode":
            T = rng.uniform(tau, tau + delta, m)
        elif model != "gradual":
            raise ValueError(model)
        ok = T >= t_end
        out[todo[ok]] = T[ok]
        todo = todo[~ok]
    raise RuntimeError("extinction inside window is too improbable for these parameters")


# ------------------------------------------------------------------------- simulators
def simulate_dataset(K, rng, model="episode", rho=1.0, rho_shape=None, g=None,
                     cal_sd=None, t0=T0, t_end=T_END, **ext):
    """Fully generative simulation.  Returns (dates DataFrame, true extinction ages).

    rho       : mean sampling rate, dates per kyr (at g = 1)
    rho_shape : None -> common rho; else rho_i ~ Gamma(shape=rho_shape, mean=rho)
    g         : SamplingCurve (default flat)
    cal_sd    : array of calibration SDs to resample from (default 0 = exact ages)
    ext       : passed to draw_extinction_ages (mu, tau, p, delta)
    """
    g = g or SamplingCurve.flat(t0, t_end)
    T = draw_extinction_ages(K, model, rng, t0=t0, t_end=t_end, **ext)
    rho_i = (np.full(K, rho) if rho_shape is None
             else rng.gamma(rho_shape, rho / rho_shape, K))
    lam = rho_i * g.mass(T, t0) / 1000.0
    n = rng.poisson(lam)
    rows = []
    for i in range(K):
        if n[i]:
            rows.append(pd.DataFrame({"taxon": i, "true_age": g.sample(T[i], t0, n[i], rng)}))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["taxon", "true_age"])
    return _observe(d, rng, cal_sd, t0, t_end), T


def simulate_conditional(n, rng, model="episode", g=None, cal_sd=None,
                         t0=T0, t_end=T_END, **ext):
    """Simulate with each taxon's number of dates fixed at n[i] (rho drops out).

    Calibration error can push a date outside the window [t_end, t0]; such dates are
    reflected back inside at the boundary they crossed, so that n is preserved exactly.
    """
    g = g or SamplingCurve.flat(t0, t_end)
    n = np.asarray(n)
    T = draw_extinction_ages(len(n), model, rng, t0=t0, t_end=t_end, **ext)
    taxon = np.repeat(np.arange(len(n)), n)
    age = g.sample(T[taxon], t0, len(taxon), rng)
    d = pd.DataFrame({"taxon": taxon, "true_age": age})
    if cal_sd is not None:
        d["cal_median"] = d.true_age + rng.normal(0, rng.choice(cal_sd, len(d)))
        d["cal_median"] = np.where(d.cal_median > t0, 2 * t0 - d.cal_median, d.cal_median)
        d["cal_median"] = np.where(d.cal_median < t_end, 2 * t_end - d.cal_median, d.cal_median)
    else:
        d["cal_median"] = d.true_age
    return d, T


def _observe(d, rng, cal_sd, t0, t_end):
    d = d.copy()
    if cal_sd is not None and len(d):
        d["cal_median"] = d.true_age + rng.normal(0, rng.choice(cal_sd, len(d)))
    else:
        d["cal_median"] = d.true_age
    return d[(d.cal_median >= t_end) & (d.cal_median <= t0)].reset_index(drop=True)


# ------------------------------------------------------------------------- summaries
def per_taxon(d, key="taxon"):
    """n, LAD (youngest), FAD (oldest) per taxon."""
    return d.groupby(key).cal_median.agg(n="size", lad="min", fad="max")


def lad_vector(d, K):
    """Youngest date per taxon index 0..K-1 (NaN if no dates)."""
    s = d.groupby("taxon").cal_median.min()
    return s.reindex(range(K)).to_numpy()
