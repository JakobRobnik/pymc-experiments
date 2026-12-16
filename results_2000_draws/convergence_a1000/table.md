Models: 37. Both converge: 0. MCLMC cheaper on 0. Speed-up (nutpie cost / MCLMC cost) over models where both converge: geometric mean nanx, median nanx. MCLMC fails on 4 (`GLM_rolling_regression`, `item_response_nba`, `malaria_hsgp`, `stochastic_volatility`), nutpie on 0 (-).

| model | MCLMC cost | MCLMC seeds | NUTS cost | NUTS seeds | speed-up |
|---|---:|---:|---:|---:|---:|
| `BEST` | 10,164 | 5/5 | fails | 0/0 | - |
| `GLM_binomial_regression` | 10,192 | 5/5 | fails | 0/0 | - |
| `GLM_censored_regression` | 10,186 | 5/5 | fails | 0/0 | - |
| `GLM_discrete_choice_mixed_logit` | 10,172 | 5/5 | fails | 0/0 | - |
| `GLM_hierarchical_binomial_rat_tumor` | 10,478 | 5/5 | fails | 0/0 | - |
| `GLM_negative_binomial_regression` | 10,502 | 5/5 | fails | 0/0 | - |
| `GLM_poisson_regression` | 10,906 | 5/5 | fails | 0/0 | - |
| `GLM_robust_ols` | 10,134 | 5/5 | fails | 0/0 | - |
| `GLM_robust_studentt` | 10,262 | 5/5 | fails | 0/0 | - |
| `GLM_rolling_regression` | fails | 0/5 | fails | 0/0 | - |
| `ab_testing_revenue` | 10,110 | 5/5 | fails | 0/0 | - |
| `air_passengers_prophet` | 10,934 | 5/5 | fails | 0/0 | - |
| `ar2` | 10,174 | 5/5 | fails | 0/0 | - |
| `copula_marginal` | 10,112 | 5/5 | fails | 0/0 | - |
| `counterfactuals_do_operator` | 10,164 | 5/5 | fails | 0/0 | - |
| `eight_schools_centered` | 11,084 | 5/5 | fails | 0/0 | - |
| `eight_schools_noncentered` | 10,196 | 5/5 | fails | 0/0 | - |
| `election88_hierarchical_logistic` | 10,132 | 5/5 | fails | 0/0 | - |
| `forecasting_structural_ar_trend_seasonal` | 10,444 | 5/5 | fails | 0/0 | - |
| `german_credit_lognormal_scale` | 10,908 | 5/5 | fails | 0/0 | - |
| `hierarchical_partial_pooling` | 10,232 | 5/5 | fails | 0/0 | - |
| `hsgp_basic_1d` | 10,216 | 5/5 | fails | 0/0 | - |
| `item_response_nba` | fails | 1/5 | fails | 0/0 | - |
| `lkj_cholesky_cov_mvnormal` | 10,114 | 5/5 | fails | 0/0 | - |
| `malaria_hsgp` | fails | 0/5 | fails | 0/0 | - |
| `mediation_analysis` | 10,272 | 5/5 | fails | 0/0 | - |
| `multilevel_covariation_intercept_slope` | 10,298 | 5/5 | fails | 0/0 | - |
| `multilevel_partial_pooling` | 10,240 | 5/5 | fails | 0/0 | - |
| `multilevel_varying_intercept_slope_noncentered` | 10,182 | 5/5 | fails | 0/0 | - |
| `neals_funnel` | 11,138 | 5/5 | fails | 0/0 | - |
| `rugby_analytics` | 10,358 | 5/5 | fails | 0/0 | - |
| `spline_cherry_blossoms` | 10,192 | 5/5 | fails | 0/0 | - |
| `sr08_wine_judges` | 10,286 | 5/5 | fails | 0/0 | - |
| `sr12_tadpole_predator` | 10,138 | 5/5 | fails | 0/0 | - |
| `sr13_district_urban_contraception` | 10,214 | 5/5 | fails | 0/0 | - |
| `sr14_correlated_varying_effects` | 10,264 | 5/5 | fails | 0/0 | - |
| `stochastic_volatility` | fails | 0/5 | fails | 0/0 | - |
