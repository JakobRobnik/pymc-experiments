"""Half step-size diagnostic of MCLMC: do the draws change when the step size is halved?

Every model is tuned with ADAPTATION adaptation samples, then run for SAMPLES samples at the tuned step size and twice
at half of it (same L, so twice the steps per sample, independent keys). The diagnostic of a model is the larger of the
two worst-coordinate W1 distances between the full-step and the half-step draws, in units of the half-step sd. Only the
position after every sample is stored. The nutpie reference is used only to score the full and half-step draws.

Usage: python diagnostic.py [--out results/diagnostic] [--models M ...] [--adaptation 1000] [--samples 2000]
                            [--chains 8] [--seed 0] [--jobs 3] [--convergence DIR] [--top 10] [--table-only]
--convergence is a `run.py --samplers mclmc` output directory made with the same adaptation; it adds the columns
"fails" (fewer than half of the seeds converged) and "seeds converged" to the table and the figure.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import common
import jax


def worst_w1(a, b):
    """Worst per-coordinate W1 of a against b in units of the sd of b."""
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    mean, sd = b.mean(0), b.std(0) + 1e-12
    return max(wasserstein_distance((a[:, j] - mean[j]) / sd[j], (b[:, j] - mean[j]) / sd[j]) for j in range(b.shape[1]))


def sample_positions(logdensity, states, params, step_size, key, num_samples, steps_each):
    """num_samples samples of steps_each steps for every chain, keeping the position after every sample."""
    def one_chain(state, L, eps, inverse_mass_matrix, k):
        sampler = common.blackjax.mclmc(logdensity, L=L, step_size=eps, inverse_mass_matrix=inverse_mass_matrix)

        def one_sample(s, kk):
            s = jax.lax.fori_loop(0, steps_each, lambda i, st: sampler.step(jax.random.fold_in(kk, i), st)[0], s)
            return s, s.position

        return jax.lax.scan(one_sample, state, jax.random.split(k, num_samples))[1]

    keys = jax.random.split(key, params.L.shape[0])
    return jax.jit(jax.vmap(one_chain))(states, params.L, step_size, params.inverse_mass_matrix, keys)


def diagnose_model(name, out, adaptation, samples, chains, seed):
    common.require_fork()
    path = Path(out) / f"{name}.jsonl"
    if path.exists():
        return
    model, logdensity, x0, layout = common.build(name)
    reference = common.load_reference(name)
    start = time.time()
    states, params, tune_steps = common.mclmc_tune(logdensity, x0, chains, adaptation, samples, seed)
    steps_per_sample, good = common.steps_per_sample_of(params, params.step_size)
    key = jax.random.PRNGKey(seed + 1)
    keys = jax.random.split(key, 3)
    run = lambda factor, k: np.asarray(sample_positions(logdensity, states, params, params.step_size / factor, k,
                                                        samples, factor * steps_per_sample))
    full, half_a, half_b = run(1, keys[0]), run(2, keys[1]), run(2, keys[2])
    finite = good & np.isfinite(full).all((1, 2)) & np.isfinite(half_a).all((1, 2)) & np.isfinite(half_b).all((1, 2))
    record = {"model": name, "adaptation": adaptation, "samples": samples, "chains": chains, "seed": seed,
              "steps_per_sample": steps_per_sample, "failed_chains": int((~finite).sum()),
              "seconds": time.time() - start}
    if finite.any():
        full, half_a, half_b = full[finite], half_a[finite], half_b[finite]
        ratio = lambda draws: (lambda w1_floor: w1_floor[0] / w1_floor[1])(common.compare(draws, reference))
        record.update(w1_full_half_a=worst_w1(full, half_a), w1_full_half_b=worst_w1(full, half_b),
                      w1_half_half=worst_w1(half_a, half_b), reference_ratio_full=ratio(full),
                      reference_ratio_half=ratio(np.concatenate([half_a, half_b])),
                      step_size_median=float(np.median(np.asarray(params.step_size)[finite])))
        record["diagnostic"] = max(record["w1_full_half_a"], record["w1_full_half_b"])
    common.append_record(path, record)
    print(name, record.get("diagnostic"), flush=True)


def ranking(out, convergence, top):
    """Rows (rank, diagnostic, model, fails, seeds converged) of the top models by diagnostic."""
    diag = {m: r[-1]["diagnostic"] for m, r in common.read_records(out).items() if "diagnostic" in r[-1]}
    seeds = {}
    if convergence:
        for model, records in common.read_records(convergence).items():
            records = [r for r in records if r["sampler"] == "mclmc"]
            seeds[model] = common.converged_seeds(records)
    rows = []
    for rank, model in enumerate(sorted(diag, key=diag.get, reverse=True)[:top], 1):
        k, n = seeds.get(model, (None, None))
        rows.append((rank, diag[model], model, None if k is None else k < n / 2, None if k is None else f"{k}/{n}"))
    return rows


def write_table(out, convergence, top, figure):
    rows = ranking(out, convergence, top)
    lines = ["| rank | diagnostic | model | fails | seeds converged |", "|---:|---:|---|---|---:|"]
    lines += [f"| {r} | {d:.3f} | `{m}` | {'-' if f is None else 'yes' if f else 'no'} | {s or '-'} |"
              for r, d, m, f, s in rows]
    (Path(out) / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    (Path(out) / "ranking.json").write_text(json.dumps(rows))
    if figure and convergence:
        try:
            import plot_table
        except ImportError:
            print(f"matplotlib missing: draw the figure with `python plot_table.py {out}/ranking.json {figure}`")
        else:
            plot_table.draw(rows, figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/diagnostic")
    parser.add_argument("--models", nargs="*", default=common.MODELS)
    parser.add_argument("--adaptation", type=float, default=1000)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--convergence", default=None)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--figure", default="results/diagnostic_table.png")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    if not args.table_only:
        common.map_models(diagnose_model, args.models, args.jobs, out=args.out, adaptation=args.adaptation,
                          samples=args.samples, chains=args.chains, seed=args.seed)
    write_table(args.out, args.convergence, args.top, args.figure)
