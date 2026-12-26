"""Files written by `--save-params DIR` of the runner scripts: the final trained parameters of one run, a pickle of numpy arrays.

File name: `<basename of --out without .json>__params.pkl`; a run_epa_mini.py call with several seeds writes one file per seed,
`<basename>__s<seed>__params.pkl`; run_predictor_trees.py writes `<arm>__s<seed>__params.pkl`. Saving only reads finished parameters.
Lives in src/ because a Kaggle kernel embeds all of src/ but only the scripts named by its jobs (scripts/kaggle_t025.py).
"""
import os
import pickle

import jax
import numpy as np

SUFFIX = "__params.pkl"


def params_path(directory, out, seed=None):
    """`out` = the --out value of the run (or any result file name); `seed` only if one result file covers several seeds."""
    base = os.path.basename(out)
    base = base[:-5] if base.endswith(".json") else base
    return os.path.join(directory, base + (f"__s{seed}" if seed is not None else "") + SUFFIX)


def to_numpy(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


def write_params(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(payload, f)
    os.replace(path + ".tmp", path)
    print(f"saved params -> {path}", flush=True)
    return path


def load_params(path):
    with open(path, "rb") as f:
        return pickle.load(f)
