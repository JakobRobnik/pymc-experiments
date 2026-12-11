"""Run MCLMC (blackjax) and NUTS (nutpie) with one global tuning length on the catalogue models.

For every model and seed each sampler is tuned with the same budget (MCLMC: adaptation samples; nutpie: tuning
iterations), then run for the same number of production samples. The number of production samples needed to match the
nutpie reference run is recorded, and the cost in gradient evaluations per chain. See common.py for the definitions.

Usage: python run.py [--out results/performance] [--models M ...] [--samplers mclmc nutpie]
                     [--mclmc-adaptation 50] [--nutpie-tune 100] [--production-samples 2000]
                     [--chains 4] [--seeds 2002 2003 2004 2005 2006] [--jobs 3] [--table-only]
Finished (model, sampler, seed) records in --out are skipped, so an interrupted run can be resumed.
"""
import argparse
import time
from pathlib import Path

import numpy as np

import common


def run_model(name, out, samplers, mclmc_adaptation, nutpie_tune, production, chains, seeds):
    """All seeds of the requested samplers on one model; appends to out/<name>.jsonl."""
    common.require_fork()
    path = Path(out) / f"{name}.jsonl"
    done = {(r["sampler"], r["seed"]) for r in common.read_records(out).get(name, [])} if path.exists() else set()
    model, logdensity, x0, layout = common.build(name)
    reference = common.load_reference(name)
    compiled = None
    for seed in seeds:
        for sampler in samplers:
            if (sampler, seed) in done:
                continue
            start = time.time()
            if sampler == "mclmc":
                draws, cost, info = common.run_mclmc(logdensity, x0, mclmc_adaptation, production, chains, seed)
                tuning = mclmc_adaptation
            else:
                import nutpie

                compiled = compiled or nutpie.compile_pymc_model(model)
                draws, cost, info = common.run_nutpie(compiled, layout, nutpie_tune, production, chains, seed)
                tuning = nutpie_tune
            record = common.record_of(name, sampler, tuning, production, chains, seed, draws, cost, info, reference,
                                      {"seconds": time.time() - start})
            common.append_record(path, record)
            print(name, sampler, seed, record["needed_samples"], record["cost"], flush=True)


def summarize(out):
    """Per-model table (median cost over seeds) and speed-up of MCLMC over nutpie; written to out/table.md."""
    records = common.read_records(out)
    rows, speedups = [], []
    for name in sorted(records):
        by = {s: [r for r in records[name] if r["sampler"] == s] for s in ("mclmc", "nutpie")}
        cells = {}
        for sampler, rs in by.items():
            k, n = common.converged_seeds(rs) if rs else (0, 0)
            cost = common.median_cost(rs) if rs else np.inf
            cells[sampler] = (cost if np.isfinite(cost) and k >= n / 2 else np.inf, f"{k}/{n}")
        speedup = cells["nutpie"][0] / cells["mclmc"][0] if np.isfinite(cells["mclmc"][0] * cells["nutpie"][0]) else None
        speedups.append(speedup)
        fmt = lambda c: f"{c:,.0f}" if np.isfinite(c) else "fails"
        rows.append(f"| `{name}` | {fmt(cells['mclmc'][0])} | {cells['mclmc'][1]} | {fmt(cells['nutpie'][0])} | "
                    f"{cells['nutpie'][1]} | {f'{speedup:.2f}x' if speedup else '-'} |")
    valid = np.array([s for s in speedups if s])
    failing = {s: [n for n, r in records.items() if [x for x in r if x["sampler"] == s]
                   and common.converged_seeds([x for x in r if x["sampler"] == s])[0]
                   < len([x for x in r if x["sampler"] == s]) / 2] for s in ("mclmc", "nutpie")}
    summary = (f"Models: {len(records)}. Both converge: {len(valid)}. MCLMC cheaper on {int((valid > 1).sum())}. "
               f"Speed-up (nutpie cost / MCLMC cost) over models where both converge: geometric mean "
               f"{np.exp(np.log(valid).mean()):.2f}x, median {np.median(valid):.2f}x. "
               f"MCLMC fails on {len(failing['mclmc'])} ({', '.join(f'`{n}`' for n in failing['mclmc']) or '-'}), "
               f"nutpie on {len(failing['nutpie'])} ({', '.join(f'`{n}`' for n in failing['nutpie']) or '-'}).")
    table = ("| model | MCLMC cost | MCLMC seeds | NUTS cost | NUTS seeds | speed-up |\n|---|---:|---:|---:|---:|---:|\n"
             + "\n".join(rows))
    (Path(out) / "table.md").write_text(summary + "\n\n" + table + "\n")
    print(summary)
    return summary, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/performance")
    parser.add_argument("--models", nargs="*", default=common.MODELS)
    parser.add_argument("--samplers", nargs="*", default=["mclmc", "nutpie"], choices=["mclmc", "nutpie"])
    parser.add_argument("--mclmc-adaptation", type=float, default=50)
    parser.add_argument("--nutpie-tune", type=int, default=100)
    parser.add_argument("--production-samples", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="*", default=[2002, 2003, 2004, 2005, 2006])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    if not args.table_only:
        common.map_models(run_model, args.models, args.jobs, out=args.out, samplers=args.samplers,
                          mclmc_adaptation=args.mclmc_adaptation, nutpie_tune=args.nutpie_tune,
                          production=args.production_samples, chains=args.chains, seeds=args.seeds)
    summarize(args.out)
