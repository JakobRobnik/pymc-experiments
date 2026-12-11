"""Regenerate the nutpie reference runs: 4 chains, 1000 tuning and 1000 draws, seed 1, unconstrained coordinates.

Usage: python models/make_reference_runs.py [MODEL ...]     (default: all models; existing files are overwritten)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common


def make(name):
    import nutpie

    model, _, _, layout = common.build(name)
    idata = nutpie.sample(nutpie.compile_pymc_model(model), chains=4, tune=1000, draws=1000, seed=1,
                          progress_bar=False, store_unconstrained=True)
    posterior = idata["posterior"]
    unconstrained = idata["unconstrained_posterior"] if "unconstrained_posterior" in idata.children else posterior
    get = lambda v: np.asarray((unconstrained if v in unconstrained.data_vars else posterior)[v])
    draws = np.concatenate([get(v).reshape(get(v).shape[0], get(v).shape[1], -1) for v, _ in layout], axis=-1)
    np.savez_compressed(Path(__file__).parent / "reference_runs" / f"{name}.npz", draws=draws.astype(np.float32))


if __name__ == "__main__":
    for name in sys.argv[1:] or common.MODELS:
        make(name)
        print("wrote", name, flush=True)
