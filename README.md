# MCLMC vs NUTS on the pymc model catalogue

Benchmark of the BlackJAX MCLMC tuner (`blackjax.mclmc_find_L_and_step_size`, fork branch `mclmc-fisher_tuning`)
against nutpie NUTS on 37 models of the [pymc-model-catalogue](https://github.com/ricardoV94/pymc-model-catalogue).
Also contains a half step-size diagnostic that flags models where MCLMC is not converged, and a script that reruns
the failed models with a smaller step size.

## Layout

```
models/                  37 catalogue models (model.py, data/*.npz) and reference_runs/<model>.npz
models/make_reference_runs.py   regenerates the references (nutpie, 4 chains, 1000 tuning, 1000 draws, seed 1)
common.py                shared code: model building, samplers, comparison to the reference, definitions
run.py                   MCLMC and NUTS with one global tuning length; per-model cost table
diagnostic.py            half step-size diagnostic; ranking table and figure
rerun_failed.py          reruns the failed models with a smaller step size (same L)
plot_table.py            draws the diagnostic table as PNG (needs only matplotlib)
reproduce.sh             runs everything below
```

## Install

Needs the BlackJAX fork whose MCLMC tuner takes `num_samples` / `num_adaptation_samples` (commit d168f02 or later, branch
`mclmc-fisher_tuning` of https://github.com/reubenharry/blackjax). `common.require_fork()` stops with an error otherwise.

```bash
pip install -r requirements.txt
pip install git+https://github.com/reubenharry/blackjax.git@mclmc-fisher_tuning
./reproduce.sh
```

## Protocol

- 4 chains. Each sampler gets one tuning length, identical for all models: MCLMC 50 adaptation samples, nutpie 100 tuning iterations.
- A *sample* of MCLMC is `ceil(L / step_size)` integrator steps (median over chains); no thinning, every step is kept. A nutpie sample is one draw.
- Cost is the number of gradient evaluations per chain, including tuning (MCLMC 2 per step, nutpie its leapfrog steps).
- Production is run for 4000 samples (MCLMC and nutpie alike); the smallest prefix (grid 5 * 1.3^k samples) whose worst-coordinate marginal Wasserstein-1 distance to the reference is at most 3 times the noise floor counts as converged. The floor is the W1 between the two halves of the reference chains.
- Reference: nutpie, 4 chains x 1000 draws after 1000 tuning iterations, seed 1, one run per model (`models/reference_runs`).
- 5 seeds (2002-2006). A model *fails* if fewer than half of the seeds converge. The cost shown is the median over the converged seeds.
- Speed-up = nutpie cost / MCLMC cost.

## Results

### 1. Performance (MCLMC 50 adaptation samples vs NUTS 100 tuning iterations, 4000 production samples)

`python run.py` -> `results/performance/table.md`

Models: 37. Both converge: 33. MCLMC cheaper on 25. Speed-up (nutpie cost / MCLMC cost) over models where both converge: geometric mean 1.91x, median 1.97x. MCLMC fails on 3 (`GLM_rolling_regression`, `item_response_nba`, `malaria_hsgp`), nutpie on 1 (`eight_schools_centered`).

| model | MCLMC cost | MCLMC seeds | NUTS cost | NUTS seeds | speed-up |
|---|---:|---:|---:|---:|---:|
| `BEST` | 656 | 5/5 | 922 | 5/5 | 1.41x |
| `GLM_binomial_regression` | 694 | 5/5 | 476 | 5/5 | 0.69x |
| `GLM_censored_regression` | 674 | 5/5 | 622 | 5/5 | 0.92x |
| `GLM_discrete_choice_mixed_logit` | 656 | 5/5 | 2,268 | 5/5 | 3.46x |
| `GLM_hierarchical_binomial_rat_tumor` | 1,084 | 5/5 | 2,738 | 5/5 | 2.53x |
| `GLM_negative_binomial_regression` | 954 | 5/5 | 2,475 | 5/5 | 2.59x |
| `GLM_poisson_regression` | 1,600 | 5/5 | 2,760 | 5/5 | 1.72x |
| `GLM_robust_ols` | 630 | 5/5 | 422 | 5/5 | 0.67x |
| `GLM_robust_studentt` | 734 | 5/5 | 865 | 5/5 | 1.18x |
| `GLM_rolling_regression` | fails | 0/4 | 2,906,506 | 3/4 | - |
| `ab_testing_revenue` | 728 | 5/5 | 597 | 5/5 | 0.82x |
| `air_passengers_prophet` | 2,092 | 5/5 | 10,220 | 5/5 | 4.89x |
| `ar2` | 768 | 5/5 | 868 | 5/5 | 1.13x |
| `copula_marginal` | 674 | 5/5 | 559 | 5/5 | 0.83x |
| `counterfactuals_do_operator` | 622 | 5/5 | 722 | 5/5 | 1.16x |
| `eight_schools_centered` | 5,354 | 5/5 | fails | 2/5 | - |
| `eight_schools_noncentered` | 668 | 5/5 | 1,067 | 5/5 | 1.60x |
| `election88_hierarchical_logistic` | 662 | 5/5 | 1,307 | 5/5 | 1.97x |
| `forecasting_structural_ar_trend_seasonal` | 3,988 | 5/5 | 2,746 | 5/5 | 0.69x |
| `german_credit_lognormal_scale` | 1,110 | 5/5 | 7,448 | 5/5 | 6.71x |
| `hierarchical_partial_pooling` | 712 | 5/5 | 1,378 | 5/5 | 1.93x |
| `hsgp_basic_1d` | 888 | 5/5 | 5,757 | 5/5 | 6.48x |
| `item_response_nba` | fails | 2/5 | 4,838 | 5/5 | - |
| `lkj_cholesky_cov_mvnormal` | 746 | 5/5 | 662 | 5/5 | 0.89x |
| `malaria_hsgp` | fails | 0/5 | 11,381 | 5/5 | - |
| `mediation_analysis` | 758 | 5/5 | 1,544 | 5/5 | 2.04x |
| `multilevel_covariation_intercept_slope` | 722 | 5/5 | 2,745 | 5/5 | 3.80x |
| `multilevel_partial_pooling` | 672 | 5/5 | 1,705 | 5/5 | 2.54x |
| `multilevel_varying_intercept_slope_noncentered` | 696 | 5/5 | 2,232 | 5/5 | 3.21x |
| `neals_funnel` | 850 | 5/5 | 831 | 5/5 | 0.98x |
| `rugby_analytics` | 872 | 5/5 | 2,362 | 5/5 | 2.71x |
| `spline_cherry_blossoms` | 1,068 | 5/5 | 1,720 | 5/5 | 1.61x |
| `sr08_wine_judges` | 732 | 5/5 | 3,332 | 5/5 | 4.55x |
| `sr12_tadpole_predator` | 640 | 5/5 | 1,637 | 5/5 | 2.56x |
| `sr13_district_urban_contraception` | 744 | 5/5 | 1,974 | 5/5 | 2.65x |
| `sr14_correlated_varying_effects` | 668 | 5/5 | 2,102 | 5/5 | 3.15x |
| `stochastic_volatility` | 7,202 | 5/5 | 25,945 | 5/5 | 3.60x |

### 2. Diagnostic (MCLMC, 1000 adaptation samples; convergence with 4000 production samples)

`python run.py --samplers mclmc --mclmc-adaptation 1000 --out results/convergence_a1000`, then `python diagnostic.py`
-> `results/diagnostic/table.md`. The diagnostic tunes, runs S samples at the tuned step size and twice at half the step
size (same L), and reports the worst-coordinate W1 between full and half step size, in units of the half-step standard
deviation (8 chains, 2000 samples, one seed). Top 10 of 37 models:

![diagnostic table](results/diagnostic_table.png)

The four models that fail at 1000 adaptation samples are ranked 1-4 by the diagnostic. Note that the failures here are
at 1000 adaptation samples: `stochastic_volatility` converges with 50 (table 1) but not with 1000, so failure depends on the tuning length.

### 3. Rerun of the failed models with half the step size

`python rerun_failed.py` -> `results/rerun_failed/table.md`. Same tuning and seeds as the 1000-adaptation run, step size x0.5, same L.

| model | seeds converged (step size x1) | seeds converged (step size x0.5) | median best W1/floor x1 | median best W1/floor x0.5 |
|---|---:|---:|---:|---:|
| `GLM_rolling_regression` | 0/5 | 0/5 | 13.3 | 7.1 |
| `item_response_nba` | 1/5 | 5/5 | 4.0 | 1.9 |
| `malaria_hsgp` | 0/5 | 5/5 | 7.8 | 1.5 |
| `stochastic_volatility` | 0/5 | 5/5 | 4.2 | 1.8 |
### 4. `GLM_rolling_regression` at a much smaller step size

`python rerun_failed.py --from results/convergence_a1000 --models GLM_rolling_regression --factor 0.03125 --production 500 --thin 10 --out results/rolling_small_step`

1000 adaptation samples, step size x1/32, same L (about 1585 steps per sample), 500 production samples, 4 chains. Every
`--thin`-th step is stored (memory only); the cost counts every step (2 gradients per step, tuning included).

| seed | MCLMC samples to converge | MCLMC gradient evaluations | best W1/floor | nutpie (tune 100) draws | nutpie gradient evaluations |
|---|---:|---:|---:|---:|---:|
| 2002 | 333 | 1,065,628 | 2.20 | 1606 | 1,691,406 |
| 2003 | 433 | 1,327,230 | 2.62 | 2088 | 2,170,173 |
| 2004 | not within 500 | - | 3.07 | 3528 | 3,642,840 |
| 2005 | not within 500 | - | 3.09 | not within 4000 | - |
| 2006 | 256 | 820,514 | 2.07 | - | - |

Median over the converged seeds: MCLMC 1.07 M (3 of 5 seeds), nutpie 2.17 M (3 of 4 seeds). MCLMC's seed-2006 run has no
nutpie counterpart because the nutpie run for that seed was stopped. This step size was chosen after seeing that seed 2002
converges there; it is not a global setting. Exploratory single-seed runs (seed 2002, thinned storage, not part of the
scripts here) gave W1/floor 13.5, 7.4, 5.5 and 4.1 at factors 1, 1/2, 1/4 and 1/8 (4.1 does not converge), and 2.9-3.2 at 1/16.
Five times longer adaptation (5000 samples) did not change the result. The worst coordinate is the observation noise
`sd_log__`: its MCLMC mean is -3.85 at the tuned step size and -4.7 to -5.0 at 1/32, against -5.35 in the reference.

## Caveats

- One nutpie reference per model; the threshold of 3 x floor is not calibrated against any error measure.
- The diagnostic is a single seed. Its gap between failing and non-failing models is large for ranks 1-3 and small for `item_response_nba` (0.36 vs 0.16 for the next model).
- `item_response_nba` is borderline: it converges in 2/5 seeds at 50 adaptation samples, 1/5 at 1000, and the W1/floor stays near 4 (threshold 3).
- `GLM_rolling_regression` does not converge with the halved step size (W1/floor 13.3 -> 7.1), but it does at 1/32 of the tuned step size (section 4). Nutpie converges on 3 of its 4 seeds at 4000 draws (it needs up to 3500 draws).
- The tables are one run each (`results/**/*.jsonl` holds every record). Cost is per chain in gradient evaluations; wall-clock time was not measured.
- `GLM_rolling_regression` has 4 seeds in table 1: seed 2006 was stopped after about a day because the nutpie run (millions of gradient evaluations per chain) had not finished. Its nutpie cost (2.9M) is far above MCLMC, but MCLMC fails on this model.
- Nutpie's only failure, `eight_schools_centered`, is borderline: its W1/floor plateaus at 3.0-3.4. Even nutpie with the reference settings (tune 1000, 1000 draws) and a new seed gave W1/floor 2.5-3.7 over four seeds, so the 3 x floor criterion is stricter than run-to-run variation for this model (checked on this model only).
- Seed 2005 of `eight_schools_centered` passed in an earlier run whose grid included 757 draws (W1/floor 2.96), but the current grid has no point there, so borderline results depend on the prefix grid.
- The rerun of the failed models and the convergence run use 4000 production samples; the diagnostic itself uses 2000.
- During `GLM_rolling_regression` pytensor prints rewrite warnings (`OverflowError ... int8`); sampling continued, and I did not check whether they affect the result.
- The model files and data come from the catalogue repository (commit 02caf55). I found no licence file there, so their redistribution terms are unverified; check before making this repository public.
- `models/reference_runs` is 150 MB; regenerating it will not reproduce it bit for bit.
