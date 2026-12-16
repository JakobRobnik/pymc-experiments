set -e
export NUTPIE_CORES=2
python run.py --out results/convergence_a1000 --samplers mclmc --mclmc-adaptation 1000 --production-samples 4000 --jobs 2
python diagnostic.py --out results/diagnostic --adaptation 1000 --samples 2000 --chains 8 --jobs 2 \
    --convergence results/convergence_a1000
python rerun_failed.py --from results/convergence_a1000 --factor 0.5 --out results/rerun_failed --jobs 2
