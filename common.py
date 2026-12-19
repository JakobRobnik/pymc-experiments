"""Shared code: model loading, MCLMC and nutpie runners, comparison with the nutpie reference runs.

Definitions used throughout
---------------------------
sample      a trajectory of length L: ceil(L / step_size) integrator steps for MCLMC (median over chains), one draw
            for nutpie. All MCLMC steps are kept (no thinning); a prefix of t samples is the first t * steps_per_sample
            draws of every chain.
cost        gradient evaluations per chain (tuning plus production up to the needed prefix); MCLMC counts two per
            step (the isokinetic McLachlan integrator), nutpie counts its leapfrog steps.
converged   worst-coordinate marginal 1D Wasserstein-1 distance to the reference (in reference-sd units) is at most
            MATCH times the floor, the same distance between the two halves of every reference chain.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import importlib
import inspect
import json
import multiprocessing
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from pymc.pytensorf import join_nonshared_inputs
from pymc.sampling.jax import get_jaxified_graph
from scipy.stats import wasserstein_distance

import blackjax

MODELS = sorted(p.stem for p in (ROOT / "models").glob("*.py") if p.stem not in ("__init__", "make_reference_runs"))
MATCH = 3.0
GRID_START, GRID_RATIO = 5, 1.3
AFTER = 2  # prefixes recorded after the first match


def require_fork():
    """Fail clearly unless blackjax is the fork with the sample-based MCLMC tuner."""
    parameters = inspect.signature(blackjax.mclmc_find_L_and_step_size).parameters
    if "num_adaptation_samples" not in parameters:
        raise RuntimeError("blackjax lacks mclmc_find_L_and_step_size(num_samples, num_adaptation_samples, ...): "
                           "install the fork (see README).")


def build(name):
    """Return the pymc model, the flat jax log-density, the flat initial point and the value-variable layout."""
    np.random.seed(0)  # ab_testing_revenue draws its data from the global numpy RNG
    model, initial_point = importlib.import_module(f"models.{name}").build_model()
    outputs, flat = join_nonshared_inputs(point=initial_point, outputs=[model.logp()], inputs=model.value_vars)
    function = get_jaxified_graph([flat], outputs)
    x0 = np.concatenate([np.ravel(initial_point[v.name]) for v in model.value_vars])
    layout = [(v.name, np.shape(initial_point[v.name])) for v in model.value_vars]
    return model, (lambda x: function(x)[0]), x0, layout


def load_reference(name):
    """Unconstrained nutpie draws, shape (chains, draws, dim)."""
    path = ROOT / "models" / "reference_runs" / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python models/make_reference_runs.py {name}`")
    return np.load(path)["draws"].astype(np.float64)


def compare(draws, reference):
    """Worst-coordinate W1 to the reference and its floor, both in reference-sd units.

    One coordinate at a time, so no full-size copy of the draws is made.
    """
    flat_reference = reference.reshape(-1, reference.shape[-1])
    flat_draws = draws.reshape(-1, draws.shape[-1])
    half = reference.shape[1] // 2
    first, second = (reference[:, :half].reshape(-1, reference.shape[-1]),
                     reference[:, half:].reshape(-1, reference.shape[-1]))
    w1, floor = 0.0, 0.0
    for j in range(flat_reference.shape[1]):
        mean, sd = flat_reference[:, j].mean(), flat_reference[:, j].std() + 1e-12
        z = lambda column: (column - mean) / sd
        w1 = max(w1, wasserstein_distance(z(flat_draws[:, j]), z(flat_reference[:, j])))
        floor = max(floor, wasserstein_distance(z(first[:, j]), z(second[:, j])))
    return float(w1), float(floor)


def prefix_grid(production):
    grid = sorted({min(production, round(GRID_START * GRID_RATIO**k)) for k in range(60)})
    return [t for t in grid if t <= production]


def needed_prefix(draws, reference, production, steps_per_sample=1, thin=1):
    """First prefix (in samples) within MATCH x floor of the reference, and the ratio curve around it.

    `draws` holds every `thin`-th step, so a prefix of t samples is the first t * steps_per_sample / thin draws.
    """
    grid, curve, hit = prefix_grid(production), [], None
    for k, t in enumerate(grid):
        w1, floor = compare(draws[:, : int(t * steps_per_sample / thin)], reference)
        curve.append((t, w1 / floor))
        if hit is None and curve[-1][1] <= MATCH:
            hit = k
        if hit is not None and k >= hit + AFTER:
            break
    return (grid[hit] if hit is not None else None), curve


def mclmc_tune(logdensity, x0, chains, adaptation, num_samples, seed):
    """Tune every chain; returns states, params and the tuning steps per chain.

    Chains start at uniform(-1, 1) around zero (the first of ten tries with a finite log-density and gradient).
    """
    key = jax.random.PRNGKey(seed)
    init_key, scatter_key, tune_key = jax.random.split(key, 3)
    tries = jax.random.uniform(scatter_key, (10, chains, x0.size), minval=-1.0, maxval=1.0)
    log_density, gradient = jax.vmap(jax.vmap(jax.value_and_grad(logdensity)))(tries)
    usable = jnp.isfinite(log_density) & jnp.all(jnp.isfinite(gradient), axis=-1)
    starts = tries[jnp.argmax(usable, axis=0), jnp.arange(chains)]

    def one_chain(x, init_key, tune_key):
        state = blackjax.mcmc.mclmc.init(position=x, logdensity_fn=logdensity, rng_key=init_key)
        kernel = lambda inverse_mass_matrix: blackjax.mcmc.mclmc.build_kernel(
            logdensity_fn=logdensity, integrator=blackjax.mcmc.mclmc.isokinetic_mclachlan,
            inverse_mass_matrix=inverse_mass_matrix)
        return blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=kernel, state=state, rng_key=tune_key, num_samples=num_samples,
            num_adaptation_samples=adaptation)

    split = lambda k: jax.random.split(k, chains)
    states, params, tune_steps = jax.jit(jax.vmap(one_chain))(starts, split(init_key), split(tune_key))
    return states, params, np.asarray(tune_steps)


def mclmc_positions(logdensity, states, params, step_size, key, num_steps, thin=1):
    """Run every chain for num_steps steps from its tuned state, keeping every `thin`-th position: (chains, steps, dim)."""
    def one_chain(state, L, eps, inverse_mass_matrix, k):
        sampler = blackjax.mclmc(logdensity, L=L, step_size=eps, inverse_mass_matrix=inverse_mass_matrix)

        def step(s, kk):
            s, _ = sampler.step(kk, s)
            return s, s.position

        def block(s, kk):
            s = jax.lax.scan(lambda t, k2: (sampler.step(k2, t)[0], None), s, jax.random.split(kk, thin))[0]
            return s, s.position

        if thin == 1:
            return jax.lax.scan(step, state, jax.random.split(k, num_steps))[1]
        return jax.lax.scan(block, state, jax.random.split(k, -(-num_steps // thin)))[1]

    keys = jax.random.split(key, params.L.shape[0])
    return jax.jit(jax.vmap(one_chain))(states, params.L, step_size, params.inverse_mass_matrix, keys)


def steps_per_sample_of(params, step_size):
    """Median over usable chains of ceil(L / step_size), and the mask of usable chains."""
    L, eps = np.asarray(params.L), np.asarray(step_size)
    good = np.isfinite(L) & np.isfinite(eps) & (eps > 1e-6)
    return (int(np.median(np.ceil(L[good] / eps[good]))) if good.any() else 1), good


def run_mclmc(logdensity, x0, adaptation, production, chains, seed, step_size_factor=1.0, thin=1):
    """Tune, run `production` samples per chain, return the draws, a cost function and a record.

    step_size_factor < 1 reruns the sampling with a smaller step size and the same L (more steps per sample).
    thin > 1 stores every `thin`-th step only (memory); the cost still counts every step.
    """
    states, params, tune_steps = mclmc_tune(logdensity, x0, chains, adaptation, production, seed)
    step_size = params.step_size * step_size_factor
    steps_per_sample, good = steps_per_sample_of(params, step_size)
    draws = np.asarray(mclmc_positions(logdensity, states, params, step_size,
                                       jax.random.PRNGKey(seed + 1), production * steps_per_sample, thin))
    good &= np.isfinite(draws).all(axis=(1, 2))
    tuning_steps = float(tune_steps.max())
    info = {"failed_chains": int((~good).sum()), "tuning_steps": tuning_steps, "steps_per_sample": steps_per_sample,
            "thin": thin, "step_size_median": float(np.median(np.asarray(step_size)[good])) if good.any() else None,
            "L_median": float(np.median(np.asarray(params.L)[good])) if good.any() else None}
    return draws[good], (lambda t: 2.0 * (tuning_steps + t * steps_per_sample)), info


def run_nutpie(compiled, layout, tune, draws, chains, seed):
    """nutpie with `tune` tuning iterations and `draws` draws; cost counts leapfrog steps."""
    import nutpie

    idata = nutpie.sample(compiled, chains=chains, cores=int(os.environ.get("NUTPIE_CORES", 2)), tune=int(tune),
                          draws=int(draws), seed=seed, progress_bar=False, store_unconstrained=True, save_warmup=True)
    posterior = idata["posterior"]
    unconstrained = idata["unconstrained_posterior"] if "unconstrained_posterior" in idata.children else posterior
    get = lambda v: np.asarray((unconstrained if v in unconstrained.data_vars else posterior)[v])
    positions = np.concatenate([get(v).reshape(get(v).shape[0], get(v).shape[1], -1) for v, _ in layout], axis=-1)
    tune_grads = float(np.asarray(idata["warmup_sample_stats"]["n_steps"]).sum(1).mean())
    cumulative = np.cumsum(np.asarray(idata["sample_stats"]["n_steps"]), axis=1).mean(0)
    return positions, (lambda t: tune_grads + float(cumulative[t - 1])), {"tuning_steps": tune_grads,
                                                                         "failed_chains": 0, "steps_per_sample": 1}


def record_of(name, sampler, tuning, production, chains, seed, draws, cost, info, reference, extra=None):
    """Convergence record: needed samples, cost and the ratio curve."""
    needed, curve = (needed_prefix(draws, reference, production, info["steps_per_sample"], info.get("thin", 1))
                     if len(draws) else (None, []))
    record = {"model": name, "sampler": sampler, "tuning": tuning, "production": production, "chains": chains,
              "seed": seed, "needed_samples": needed, "cost": cost(needed) if needed else None, "curve": curve,
              "blackjax": getattr(blackjax, "__file__", ""), **info, **(extra or {})}
    return record


def append_record(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


def read_records(directory):
    """All records of a results directory, grouped by model."""
    records = {}
    for path in sorted(Path(directory).glob("*.jsonl")):
        for line in open(path):
            record = json.loads(line)
            records.setdefault(record["model"], []).append(record)
    return records


def converged_seeds(records):
    """(number of converged records, number of records)."""
    return sum(bool(r["needed_samples"]) for r in records), len(records)


def median_cost(records):
    """Median cost over seeds, infinite when fewer than half of them converged."""
    return float(np.median([r["cost"] if r["cost"] else np.inf for r in records]))


def map_models(worker, models, jobs, **kwargs):
    """Call worker(model, **kwargs) for every model, in `jobs` processes (spawned, low priority)."""
    if jobs <= 1:
        for model in models:
            worker(model, **kwargs)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context, initializer=os.nice, initargs=(10,)) as pool:
        futures = [pool.submit(worker, model, **kwargs) for model in models]
        for future in futures:
            future.result()
