#!/bin/bash
# Reproduce every result in the README. Uses 2 worker processes (nutpie 2 cores each) at low priority.
set -e
cd "$(dirname "$0")"
export NUTPIE_CORES=2

# 1. performance: MCLMC with 50 adaptation samples vs nutpie with 100 tuning iterations, 4000 production samples
python run.py --out results/performance --mclmc-adaptation 50 --nutpie-tune 100 --production-samples 4000 --jobs 2

# 2. convergence of MCLMC with 1000 adaptation samples (the setting of the diagnostic)
python run.py --out results/convergence_a1000 --samplers mclmc --mclmc-adaptation 1000 --production-samples 4000 --jobs 2

# 3. half step-size diagnostic with the same tuning
python diagnostic.py --out results/diagnostic --adaptation 1000 --samples 2000 --chains 8 --jobs 2 \
    --convergence results/convergence_a1000

# 4. rerun the failed models with half the tuned step size
python rerun_failed.py --from results/convergence_a1000 --factor 0.5 --out results/rerun_failed --jobs 2

# 5. GLM_rolling_regression at 1/32 of the tuned step size (thinned storage, see README)
python rerun_failed.py --from results/convergence_a1000 --models GLM_rolling_regression --factor 0.03125 \
    --production 500 --thin 10 --out results/rolling_small_step --jobs 1
