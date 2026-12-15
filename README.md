# Late-Pleistocene megafauna: abrupt or staggered extinction?

The assignments are in [README-undergrad.md](README-undergrad.md) and [README-grad.md](README-grad.md).

## Data

Direct radiocarbon dates on bones, teeth, horn, hoof and dung of extinct large mammals from the
contiguous US and southern Canada (Broughton & Weitzel 2018, *Nature Communications* 9:5441, CC BY
4.0), recalibrated to calendar years before present (BP) with IntCal20. Only dates that passed the
source's quality screen are included. Each date shows that the taxon was alive then *and* that a
specimen was preserved, found, and chosen for dating. The youngest date of a taxon is therefore
earlier than its true extinction.

- `data/megafauna_dates_clean.csv`: one row per date, with taxon, site, the radiocarbon age and its
  error, the calibrated age (`cal_median`, `cal_sd`, 95% interval), the material dated, and `method`
  (`AMS` or `ST`, conventional).

`load_cohort()` in `simulator.py` keeps dates between 40,000 and 8,000 BP (488 dates on 20 taxa) and
returns them together with a table of each taxon's number of dates `n` and youngest date `lad`.
`load_cohort(ams_only=True)` keeps only AMS dates. About 37 genera went extinct over this period;
those with no dates are missing from the data.

## Model

Ages are in years BP (larger is older), over the window $[t_{\text{end}}, t_0]$ = [8,000, 40,000].
For taxon $i$ with dates $j = 1, \dots, n_i$:

$$
\begin{aligned}
T_i &\sim \text{Uniform}(\tau, \tau + \delta) \\
\rho_i &\sim \text{Gamma}(\text{shape } k, \text{mean } \rho) \\
\{X_{ij}\} \mid T_i, \rho_i &\sim \text{Poisson process on } [T_i, t_0] \text{ with intensity } \rho_i\, g(t) \\
Y_{ij} \mid X_{ij} &\sim \text{Normal}(X_{ij}, \sigma_{ij}^2)
\end{aligned}
$$

independently across taxa and dates.

All taxa die out during an extinction episode that ends at age $\tau$ and lasts $\delta$ years;
$\delta = 0$ means they all die at once. Before it dies, each taxon leaves datable specimens at a
rate $\rho_i$ that differs between taxa, scaled by a curve $g(t)$ (mean 1) that describes how sampling
varies through time. Each specimen's age is measured with calibration error. Only dates inside the
window are kept, and taxa with no dates are not seen.

If we condition on each taxon's number of dates $n_i$, $\rho_i$ drops out: the $n_i$ true ages are
independent draws from the density proportional to $g$ on $[T_i, t_0]$. `simulate_conditional` uses
this version; `simulate_dataset` simulates the full model for a cohort of $K$ taxa.

Options for variations:

- `model="gradual"`: no episode; each taxon dies at a constant rate $\mu$ per kyr,
  $t_0 - T_i \sim \text{Exponential}(\mu)$.
- `model="pulse"`: background rate $\mu$, plus a pulse at age $\tau$ that kills each surviving
  taxon with probability $p$.
- `g=...`: the default $g$ is flat. `empirical_sampling_curve` estimates a piecewise-constant $g$ from
  the pooled dates.
- `rho_shape=None`: all taxa share the same $\rho$.

```python
import numpy as np
from simulator import load_cohort, simulate_conditional
dates, taxa = load_cohort()
sim, T = simulate_conditional(taxa.n, np.random.default_rng(1), model="episode",
                              tau=12_000, delta=2_000, cal_sd=dates.cal_sd)
```

`cal_sd` is resampled to give each simulated date a calibration error $\sigma_{ij}$.

Setup: `pip install -r requirements.txt`. `prepare_data.py` rebuilds the CSV from the source
spreadsheet; you do not need to run it.
