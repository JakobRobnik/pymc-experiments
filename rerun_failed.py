"""Rerun the models that failed with a smaller step size.

Takes a `run.py` output directory, selects the models on which MCLMC converged in fewer than half of the seeds, and
reruns them with exactly the same tuning, seeds, chains and production samples, but with the tuned step size multiplied
by FACTOR (L unchanged, so each sample has 1 / FACTOR times as many steps). The cost counts the extra steps.

Usage: python rerun_failed.py --from results/convergence_a1000 [--factor 0.5] [--out results/rerun_failed]
                              [--models M ...] [--jobs 3] [--production N] [--thin K]
"""
import argparse
from pathlib import Path

import numpy as np

import common


def rerun_model(name, source, out, factor, production=None, thin=1):
    common.require_fork()
    path = Path(out) / f"{name}.jsonl"
    done = {r["seed"] for r in common.read_records(out).get(name, [])} if path.exists() else set()
    before = [r for r in common.read_records(source)[name] if r["sampler"] == "mclmc"]
    adaptation, chains = before[0]["tuning"], before[0]["chains"]
    production = production or before[0]["production"]
    model, logdensity, x0, layout = common.build(name)
    reference = common.load_reference(name)
    for seed in sorted(r["seed"] for r in before):
        if seed in done:
            continue
        draws, cost, info = common.run_mclmc(logdensity, x0, adaptation, production, chains, seed, factor, thin)
        record = common.record_of(name, "mclmc", adaptation, production, chains, seed, draws, cost, info, reference,
                                  {"step_size_factor": factor})
        common.append_record(path, record)
        print(name, seed, record["needed_samples"], flush=True)


def best_ratio(records):
    return float(np.median([min(c[1] for c in r["curve"]) if r["curve"] else np.inf for r in records]))


def summarize(source, out, factor):
    before_all, after_all = common.read_records(source), common.read_records(out)
    lines = [f"| model | seeds converged (step size x1) | seeds converged (step size x{factor:g}) | "
             f"median best W1/floor x1 | median best W1/floor x{factor:g} |", "|---|---:|---:|---:|---:|"]
    for name in sorted(after_all):
        before = [r for r in before_all[name] if r["sampler"] == "mclmc"]
        after = after_all[name]
        kb, nb = common.converged_seeds(before)
        ka, na = common.converged_seeds(after)
        lines.append(f"| `{name}` | {kb}/{nb} | {ka}/{na} | {best_ratio(before):.1f} | {best_ratio(after):.1f} |")
    (Path(out) / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", required=True)
    parser.add_argument("--factor", type=float, default=0.5)
    parser.add_argument("--out", default="results/rerun_failed")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--production", type=int, default=None, help="production samples (default: as in --from)")
    parser.add_argument("--thin", type=int, default=1, help="store every THIN-th step (memory only)")
    args = parser.parse_args()
    records = common.read_records(args.source)
    failed = args.models or [m for m, rs in sorted(records.items())
                             if [r for r in rs if r["sampler"] == "mclmc"]
                             and common.converged_seeds([r for r in rs if r["sampler"] == "mclmc"])[0]
                             < len([r for r in rs if r["sampler"] == "mclmc"]) / 2]
    print("failed models:", failed, flush=True)
    common.map_models(rerun_model, failed, args.jobs, source=args.source, out=args.out, factor=args.factor,
                    production=args.production, thin=args.thin)
    summarize(args.source, args.out, args.factor)
