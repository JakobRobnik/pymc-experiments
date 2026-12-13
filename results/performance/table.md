Models: 37. Both converge: 33. MCLMC cheaper on 25. Speed-up (nutpie cost / MCLMC cost) over models where both converge: geometric mean 1.91x, median 1.97x. MCLMC fails on 3 (`GLM_rolling_regression`, `item_response_nba`, `malaria_hsgp`), nutpie on 2 (`GLM_rolling_regression`, `eight_schools_centered`).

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
| `GLM_rolling_regression` | fails | 0/5 | fails | 2/5 | - |
| `ab_testing_revenue` | 728 | 5/5 | 597 | 5/5 | 0.82x |
| `air_passengers_prophet` | 2,092 | 5/5 | 10,220 | 5/5 | 4.89x |
| `ar2` | 768 | 5/5 | 868 | 5/5 | 1.13x |
| `copula_marginal` | 674 | 5/5 | 559 | 5/5 | 0.83x |
| `counterfactuals_do_operator` | 622 | 5/5 | 722 | 5/5 | 1.16x |
| `eight_schools_centered` | 5,354 | 5/5 | fails | 2/5 | - |
| `eight_schools_noncentered` | 668 | 5/5 | 1,067 | 5/5 | 1.60x |
| `election88_hierarchical_logistic` | 662 | 5/5 | 1,307 | 5/5 | 1.97x |
| `forecasting_structural_ar_trend_seasonal` | 3,988 | 4/5 | 2,746 | 5/5 | 0.69x |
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
| `sr14_correlated_varying_effects` | 668 | 5/5 | 2,057 | 5/5 | 3.08x |
| `stochastic_volatility` | 7,202 | 5/5 | 25,945 | 5/5 | 3.60x |
